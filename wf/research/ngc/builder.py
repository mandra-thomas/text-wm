"""NGC4666 items, sample and prompts (design EXP2, sections 2 and 3).

Every condition is the item's RQ2 prompt (`build_messages`, few-shot set 1, history only) with exactly one line of
the query history changed: the task line. The no-task condition deletes that line and the newline before it.
Readouts: "cand" ends "Next observation:"; "yn" replaces that ending with rq1v's question.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from wf import lexsem, rq1, rq1v
from wf.scoring.logodds import build_messages

from .params import (ALL_CONDITIONS, BASE, ITEMS_TXT, ITEMS_TXT_SHA256, N_POPULATION, N_POPULATION_GAMES,
                     NEEDS_CONTROL, READOUTS)

ENDING = "Next observation:"
TASK_RE = re.compile(r"^Your task is to:.*$", re.MULTILINE)


# ---------------- items and sample (section 2) ----------------

def load_population() -> tuple[list[dict], list[dict]]:
    """RQ2's 4,666 primary failures and 292 determined successes (wave B's item sets; RUNS_DIR must point at the run
    folder holding rq12_transitions_s0..s2)."""
    from wf import rq1x
    from wf.rq2 import load_items

    sets = rq1x.rq1x_sets(load_items())
    primary, successes = sets["primary"], sets["successes"]
    if len(primary) != N_POPULATION or len({t["game_id"] for t in primary}) != N_POPULATION_GAMES:
        raise ValueError(f"population has {len(primary)} items in {len({t['game_id'] for t in primary})} games, "
                         f"not {N_POPULATION} in {N_POPULATION_GAMES}")
    return primary, successes


def sample_key(tid: str) -> str:
    return hashlib.sha256(f"NGC4666|{tid}".encode()).hexdigest()


def draw_sample(primary: list[dict]) -> list[dict]:
    """Per game: order by sha256_hex('NGC4666|' + id), keep the first ceil(n_g/3). Depends on ids only."""
    by: dict[str, list[dict]] = defaultdict(list)
    for t in primary:
        by[t["game_id"]].append(t)
    out = []
    for g in sorted(by):
        items = sorted(by[g], key=lambda t: sample_key(t["id"]))
        out += items[: math.ceil(len(items) / 3)]
    return sorted(out, key=lambda t: t["id"])


def ids_text(ids: list[str]) -> str:
    return "".join(f"{i}\n" for i in sorted(ids))


def frozen_ids() -> list[str]:
    raw = ITEMS_TXT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ITEMS_TXT_SHA256:
        raise ValueError(f"{ITEMS_TXT} does not have the frozen SHA-256 {ITEMS_TXT_SHA256[:8]}...")
    return raw.decode().split()


def x_first(tid: str) -> bool:
    """Assertion order in conditions 8 to 10: X first iff the first byte of sha256('NGC4666-order|' + id) is even."""
    return hashlib.sha256(f"NGC4666-order|{tid}".encode()).digest()[0] % 2 == 0


def control_object(t: dict) -> str | None:
    """The control object C (lexsem.control_object, word-count description length, model-independent); None when
    the item has none."""
    try:
        return lexsem.control_object(t)
    except ValueError:
        return None


def step0(t: dict) -> bool:
    return int(t.get("history_len", 0)) == 0


def verb(t: dict) -> str:
    return t["action"].split()[0]


def names_x(t: dict) -> bool | None:
    """Among later-step items: does the history after the task line name X? None at step 0."""
    from wf.interp.prompts import mentions_action_object

    return None if step0(t) else bool(mentions_action_object(t))


def item_meta(t: dict, lexsem_ids: set[str] | frozenset = frozenset()) -> dict:
    return {"id": t["id"], "game_id": t["game_id"], "state": f"{t['game_id']}|{t.get('state_idx')}",
            "x": t["goal_object"], "y": t.get("swapped_goal_object"), "control": control_object(t),
            "x_first": x_first(t["id"]), "step0": step0(t), "verb": verb(t), "names_x": names_x(t),
            "lexsem": t["id"] in lexsem_ids}


# ---------------- conditions (section 3) ----------------

def task_line(t: dict, cond: str, ctrl: str | None = None) -> str | None:
    """The query's task line under `cond` (None for no task line). Refuses an item without a swapped task, and a
    carrier condition without a control object."""
    real, swapped = t["task_line"], t.get("swapped_task_line")
    x, y = t["goal_object"], t.get("swapped_goal_object")
    if not swapped or not y:
        raise ValueError(f"{t['id']}: needs a swapped task")
    if cond in NEEDS_CONTROL and not ctrl:
        raise ValueError(f"{t['id']}: {cond} needs a control object")
    both = ([rq1.mention_sentence(x), rq1.mention_sentence(y)] if x_first(t["id"])
            else [rq1.mention_sentence(y), rq1.mention_sentence(x)])
    lines = {
        "real": real, "swapped": swapped, "neutral": rq1.ABSENT_LINE,
        "swapped_assert_x": f"{swapped} {rq1.mention_sentence(x)}",
        "swapped_assert_c": f"{swapped} {rq1.mention_sentence(ctrl)}" if ctrl else None,
        "swapped_word_x": f"{swapped} {lexsem.sentence(x, 'use')}",
        "swapped_word_c": f"{swapped} {lexsem.sentence(ctrl, 'use')}" if ctrl else None,
        "real_both": " ".join([real] + both), "swapped_both": " ".join([swapped] + both),
        "neutral_both": " ".join([rq1.ABSENT_LINE] + both), "no_task": None,
        "real_assert_x": f"{real} {rq1.mention_sentence(x)}",
        "neutral_assert_x": f"{rq1.ABSENT_LINE} {rq1.mention_sentence(x)}",
        "real_assert_y": f"{real} {rq1.mention_sentence(y)}",
    }
    if cond not in lines:
        raise ValueError(f"unknown condition {cond!r}")
    return lines[cond]


def delete_task_line(content: str) -> str:
    """Delete the one task line of the query and the newline before it."""
    found = list(TASK_RE.finditer(content))
    if len(found) != 1:
        raise ValueError(f"expected exactly one task line in the query, found {len(found)}")
    m = found[0]
    if m.start() == 0 or content[m.start() - 1] != "\n":
        raise ValueError("the task line is not preceded by a newline")
    return content[: m.start() - 1] + content[m.end():]


def to_yes_no(msgs: list[dict[str, str]], tid: str = "") -> list[dict[str, str]]:
    last = msgs[-1]
    if not last["content"].endswith(ENDING):
        raise ValueError(f"{tid}: prompt does not end with {ENDING!r}")
    return msgs[:-1] + [{**last, "content": last["content"][: -len(ENDING)] + rq1v.YN_QUESTION}]


def messages(t: dict, cond: str, readout: str, ctrl: str | None = None) -> list[dict[str, str]] | None:
    """The prompt of item `t` under condition `cond` and readout `readout`; None for a carrier condition on an item
    without a control object."""
    if readout not in READOUTS:
        raise ValueError(readout)
    if cond in NEEDS_CONTROL and not ctrl:
        return None
    if cond == "no_task":
        task_line(t, "real")  # the same item checks
        msgs = build_messages(t, "aligned", task_line=t["task_line"])
        msgs = msgs[:-1] + [{**msgs[-1], "content": delete_task_line(msgs[-1]["content"])}]
    else:
        msgs = build_messages(t, "aligned", task_line=task_line(t, cond, ctrl))
    return to_yes_no(msgs, t["id"]) if readout == "yn" else msgs


def success_messages(t: dict, readout: str) -> list[dict[str, str]]:
    """A competence-set success under the neutral line (no swapped task needed)."""
    msgs = build_messages(t, "aligned", task_line=rq1.ABSENT_LINE)
    return to_yes_no(msgs, t["id"]) if readout == "yn" else msgs


def item_prompts(t: dict, conds: tuple[str, ...] = ALL_CONDITIONS, ctrl: str | None = None) -> dict:
    """{(cond, readout): messages} for every condition the item has."""
    out = {}
    for c in conds:
        for r in READOUTS:
            m = messages(t, c, r, ctrl)
            if m is not None:
                out[(c, r)] = m
    return out


# ---------------- G0 prompt checks (section 6) ----------------

def _lines(text: str) -> list[str]:
    return text.split("\n")


def differs_only_in_task_line(base: list[dict[str, str]], other: list[dict[str, str]], deletion: bool) -> bool:
    """True iff `other` equals `base` except for the query's task line (replaced), or, with `deletion`, except for
    that line's removal. The system message and the examples must be byte-identical."""
    if len(base) != len(other) or any(a != b for a, b in zip(base[:-1], other[:-1])):
        return False
    a, b = base[-1], other[-1]
    if {k: v for k, v in a.items() if k != "content"} != {k: v for k, v in b.items() if k != "content"}:
        return False
    la, lb = _lines(a["content"]), _lines(b["content"])
    ia = [i for i, line in enumerate(la) if line.startswith("Your task is to:")]
    if len(ia) != 1:
        return False
    i = ia[0]
    if deletion:
        return lb == la[:i] + la[i + 1:]
    ib = [j for j, line in enumerate(lb) if line.startswith("Your task is to:")]
    return len(lb) == len(la) and ib == [i] and lb[:i] == la[:i] and lb[i + 1:] == la[i + 1:]


def g0_prompt_problems(t: dict, prompts: dict, forbidden: tuple[str, ...] = ()) -> list[str]:
    """Every G0 prompt problem of one item: a condition that differs from its base in more than the task line, and a
    forbidden string (Ministral-3-8B's default-prompt markers) in any rendered prompt text."""
    probs = []
    for (c, r), m in prompts.items():
        base = BASE.get(c)
        if base is not None and (base, r) in prompts:
            if not differs_only_in_task_line(prompts[(base, r)], m, deletion=(c == "no_task")):
                probs.append(f"{t['id']}: {c}/{r} differs from {base} in more than the task line")
        for s in forbidden:
            if any(s in x["content"] for x in m):
                probs.append(f"{t['id']}: {c}/{r} contains {s!r}")
    # the balanced conditions carry the same two assertions in the same, hash-fixed order
    x, y = rq1.mention_sentence(t["goal_object"]), rq1.mention_sentence(t["swapped_goal_object"])
    want = f" {x} {y}" if x_first(t["id"]) else f" {y} {x}"
    for c, head in (("real_both", t["task_line"]), ("swapped_both", t["swapped_task_line"]),
                    ("neutral_both", rq1.ABSENT_LINE)):
        for r in READOUTS:
            if (c, r) in prompts:
                lines = [ln for ln in _lines(prompts[(c, r)][-1]["content"]) if ln.startswith("Your task is to:")]
                if lines != [head + want]:
                    probs.append(f"{t['id']}: {c}/{r} does not carry the two assertions in the item's order")
    return probs


# ---------------- sample description (section 11 builder test) ----------------

def describe_sample(sample: list[dict], lexsem_ids: set[str]) -> dict:
    metas = [item_meta(t, lexsem_ids) for t in sample]
    later = [m for m in metas if not m["step0"]]
    return {"n_items": len(metas), "n_games": len({m["game_id"] for m in metas}),
            "x_first": sum(m["x_first"] for m in metas), "y_first": sum(not m["x_first"] for m in metas),
            "step0": sum(m["step0"] for m in metas), "later": len(later),
            "later_history_names_x": sum(bool(m["names_x"]) for m in later),
            "later_history_does_not_name_x": sum(not m["names_x"] for m in later),
            "verbs": dict(sorted(Counter(m["verb"] for m in metas).items())),
            "control_object_coverage": sum(m["control"] is not None for m in metas),
            "lexsem_overlap": sum(m["lexsem"] for m in metas)}


def ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256(ids_text(ids).encode()).hexdigest()


def write_ids(path: Path, ids: list[str]) -> None:
    path.write_text(ids_text(ids))
