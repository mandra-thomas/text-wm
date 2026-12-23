"""TextCraft action grammar and canonical form (CLX design v3, section 4).

Accepted forms: `get <n> <item>`, `craft <n> <item> using <n> <item>[, <n> <item>]*` and `inventory`.
Canonicalisation: lower case; strip a `minecraft:` prefix and surrounding whitespace; collapse internal whitespace;
integers without leading zeros; ingredient list sorted by item name. A sample that does not parse is discarded and
counted, never repaired.

Only formatting around the action is removed before matching (pilot rule, frozen in CLX_PILOT_SPEC): the first
non-empty line of the completion; a leading "Action:" label or ">" prompt marker; surrounding backticks or quotes;
one trailing period. Nothing inside the action is changed except by the canonical form above.
"""
from __future__ import annotations

import re

_ITEM = r"[a-z0-9_:' \-]+?"
_GET = re.compile(rf"^get (\d+) ({_ITEM})$")
_CRAFT = re.compile(rf"^craft (\d+) ({_ITEM}) using (.+)$")
_ING = re.compile(rf"^(\d+) ({_ITEM})$")
_LEAD = re.compile(r"^(?:action\s*:\s*|>\s*)", re.I)


def _item(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip())
    s = re.sub(r"^minecraft:", "", s)
    return s.strip()


def canonical(action: str) -> str | None:
    """Canonical form of one action string, or None if it is outside the grammar."""
    a = re.sub(r"\s+", " ", action.strip().lower())
    if a == "inventory":
        return "inventory"
    m = _GET.match(a)
    if m:
        item = _item(m.group(2))
        return f"get {int(m.group(1))} {item}" if item else None
    m = _CRAFT.match(a)
    if m:
        out = _item(m.group(2))
        ings = []
        for part in m.group(3).split(","):
            mi = _ING.match(part.strip())
            if not mi or not _item(mi.group(2)):
                return None
            ings.append((_item(mi.group(2)), int(mi.group(1))))
        if not out or not ings:
            return None
        ings.sort()
        return f"craft {int(m.group(1))} {out} using " + ", ".join(f"{n} {i}" for i, n in ings)
    return None


def parse(completion: str) -> str | None:
    """Canonical action from one model completion, or None (unparsed)."""
    lines = [ln for ln in completion.splitlines() if ln.strip()]
    if not lines:
        return None
    s = lines[0].strip()
    s = _LEAD.sub("", s).strip()
    s = s.strip("`\"'").strip()
    if s.endswith("."):
        s = s[:-1]
    return canonical(s)
