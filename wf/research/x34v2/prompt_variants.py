"""Prompt variants for X34 v2 scoring: a small registry of renderers, selected by `--prompt-variant`.

  primary         the design's prompt, exactly as `wf.research.x34.prompts.messages` renders it: v1's system text,
                  action rules paragraph, few-shot examples and message structure, with v2's notes line and the
                  "(observation not recorded)" tail replies carried inside the item's own history (design §3.3). Owner
                  decision 2026-12-14: accepted as written, no new few-shot example in the primary prompt.
  notes_reworded  secondary robustness variant (notes/research/X34v2_robustness_spec.md): the same messages, except
                  that the item's notes line (the first line of its history) is replaced by `reworded_notes` (the same
                  facts in other words and another order) and each tail reply "(observation not recorded)" by
                  ALT_UNRECORDED. Nothing else changes.
  fewshot_gap     secondary robustness variant: the primary messages plus ONE added few-shot example, after v1's three
                  and before the item, whose history shows the notes line and a four-action unrecorded tail. The
                  example is frozen in GAP_EXAMPLE_FILE (SHA-256 pinned in GAP_EXAMPLE_SHA256, checked on load;
                  `build_gap_example` rebuilds it from one world from V2_EXAMPLE_SEED): a settled success ("pick up the
                  X" with X seen in the cell now in front before the gap) under v1's NEUTRAL task line, which names no
                  object (adversarial review M1). The item's own turn is unchanged.
  robustness      the name of the earlier stub: still refused. The robustness check runs the two named variants above.

A renderer has the signature `render(spec, t, arm, fewshot) -> list[dict]` (chat messages; `spec` may be None, which
renders the unfolded messages used for the prompt manifest; `fewshot` is the dict {"babyai": [...], ...} or v1's BabyAI
example list). Every variant must keep the arm's task line as the only difference between the three lines of one item
(`only_task_line_differs`); a variant that breaks this is refused. The robustness variants are BabyAI-only.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
from pathlib import Path
from typing import Callable

from wf.research.x34 import prompts as P

Renderer = Callable[..., list]


def _primary(spec, t: dict, arm: str, fewshot: dict) -> list[dict]:
    msgs = P.messages(spec, t, arm, fewshot)
    if msgs is None:
        raise ValueError(f"{t['id']} {arm}: no prompt for this item")
    return msgs


def _examples(fewshot) -> list[dict]:
    return fewshot["babyai"] if isinstance(fewshot, dict) else list(fewshot)


def _babyai_only(t: dict) -> None:
    if t.get("env") != "babyai":
        raise ValueError(f"{t.get('id')}: the robustness variants render BabyAI items only")


ALT_UNRECORDED = "(reply not recorded)"  # neutral: does not imply that the action worked (review m7)
V2_EXAMPLE_SEED = 2_100_000  # in v1's example partition (2,000,000 onwards), beyond v1's own example search (+500)
V2_EXAMPLE_SEARCH = 200
LEVEL = "BabyAI-PutNextLocal-v0"
GAP_EXAMPLE_FILE = Path(__file__).with_name("fewshot_gap_x4v2.json")
GAP_EXAMPLE_SHA256 = "7f0e6778da0b8936c63b489b41280cf04e47084fc4350fe9424f9884304f8f40"
_OBJ_LIST = re.compile(r"holds (\d+) objects: (.*)\.$")


# ---------------- (i) reworded notes line and unrecorded marker ----------------

def reworded_notes(notes_line: str) -> str:
    """The notes line's facts in other words and another order: room size and object list first, then the policy,
    then the view convention. Same facts: random actions independent of the task; the view spans the agent's own row
    and the 6 rows ahead, 3 cells to each side; it lists the objects there and the walls in the agent's row and column;
    empty cells and everything behind the agent are left out; 6 by 6 floor cells; the number and list of objects."""
    from wf.research.x34v2.items import HEADER_PREFIX

    if not notes_line.startswith(HEADER_PREFIX):
        raise ValueError("not a v2 notes line")
    m = _OBJ_LIST.search(notes_line)
    if m is None:
        raise ValueError("notes line without an object list")
    n, objs = m.group(1), m.group(2)
    return (f"About this log: there are {n} objects in the room ({objs}), whose floor is 6 by 6 cells. Each of the "
            "agent's actions was picked at random and has nothing to do with the task. A view takes in the agent's "
            "own row and the 6 rows in front of it, 3 cells to the left and right; it lists each object in that area "
            "and any wall in the agent's row or column, and never mentions empty cells or anything behind the agent.")


def _reword_history(history_text: str) -> str:
    from wf.research.x34v2.items import UNRECORDED

    lines = history_text.split("\n")
    lines[0] = reworded_notes(lines[0])
    return "\n".join(ALT_UNRECORDED if ln == UNRECORDED else ln for ln in lines)


def notes_reworded(spec, item: dict, arm: str, fewshot) -> list[dict]:
    _babyai_only(item)
    return P.x4_messages(dict(item, history_text=_reword_history(item["history_text"])), arm, _examples(fewshot), spec)


# ---------------- (ii) one added few-shot example showing the notes line and the gap ----------------

def build_gap_example() -> dict:
    """Rebuild the frozen example: the first world from V2_EXAMPLE_SEED (seed order) that gives a tail-gap I1 item by
    the builder's own rules, with its task line replaced by v1's neutral line. Deterministic; no model."""
    from wf.research.x34 import babyai as B
    from wf.research.x34v2 import generator as G
    from wf.research.x34v2 import items as I
    import collections
    import random

    reasons = collections.Counter()
    for seed in range(V2_EXAMPLE_SEED, V2_EXAMPLE_SEED + V2_EXAMPLE_SEARCH):
        w = I.gi_walk(LEVEL, seed)
        m = G.level_model(w["u0"])
        order = [(t, j) for t in range(I.MIN_T, I.MAX_T + 1) for j in range(I.N_TAILS)]
        random.Random(f"{I.GI_SEED}|example|{LEVEL}|{seed}").shuffle(order)
        for t, j in order:
            c = I.candidate(w, t, j, "i1", m, reasons)
            rec = c and I._checked(LEVEL, seed, "example", c, reasons)
            if rec:
                hist = rec["history_text"].replace(rec["task_line"], B.NEUTRAL_LINE)
                return {"role": "gap_success_neutral_line", "world": f"{LEVEL}/{seed}", "history": hist,
                        "action": rec["action"], "observation": f"You pick up the {rec['goal_object']}.",
                        "engine_pickup_lifts": rec["engine_pickup_lifts_x"]}
    raise RuntimeError("no gap example in the search window")


@functools.lru_cache(maxsize=1)
def gap_example() -> dict:
    """The frozen added example, read from GAP_EXAMPLE_FILE after checking its SHA-256 (review M1: not regenerated at
    run time, so a later builder change cannot silently change the prompt)."""
    raw = GAP_EXAMPLE_FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != GAP_EXAMPLE_SHA256:
        raise ValueError(f"{GAP_EXAMPLE_FILE.name}: SHA-256 differs from the pinned value")
    return json.loads(raw)["example"]


def fewshot_gap(spec, item: dict, arm: str, fewshot) -> list[dict]:
    _babyai_only(item)
    return P.x4_messages(item, arm, _examples(fewshot) + [gap_example()], spec)



# ---------------------------------------------------------------------------------------------------------------
# ROBUSTNESS VARIANT STUB: to be filled from notes/research/X34v2_robustness_spec.md (not written by this module's
# author). Fill `_robustness`, add it to VARIANTS under the spec's name, add a test that its three lines differ only in
# the task line and that "primary" is unchanged, then re-freeze. Nothing may score it before then.
# ---------------------------------------------------------------------------------------------------------------
def _robustness(spec, t: dict, arm: str, fewshot: dict) -> list[dict]:  # pragma: no cover - stub
    raise NotImplementedError("use the named robustness variants: notes_reworded, fewshot_gap")


VARIANTS: dict[str, Renderer] = {"primary": _primary, "notes_reworded": notes_reworded, "fewshot_gap": fewshot_gap}
REGISTRY = VARIANTS  # alias
ROBUSTNESS_VARIANTS = ("notes_reworded", "fewshot_gap")
STUBS: dict[str, Renderer] = {"robustness": _robustness}  # the old stub name stays refused


def get(name: str) -> Renderer:
    if name in STUBS and name not in VARIANTS:
        raise SystemExit(f"prompt variant {name!r} is a stub name: refused; the robustness check uses "
                         f"{list(ROBUSTNESS_VARIANTS)} (X34v2_robustness_spec.md)")
    if name not in VARIANTS:
        raise SystemExit(f"unknown prompt variant {name!r}; known {sorted(VARIANTS)}")
    return VARIANTS[name]


def render(name: str, spec, t: dict, arm: str, fewshot: dict) -> list[dict]:
    return get(name)(spec, t, arm, fewshot)


def prompt_sha(msgs: list[dict]) -> str:
    """SHA-256 of the messages as canonical JSON (roles and contents, in order)."""
    return hashlib.sha256(json.dumps(msgs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def only_task_line_differs(name: str, t: dict, fewshot: dict) -> bool:
    """The variant's three lines differ only in the task line, for each readout form (v1's check, any renderer)."""
    if name == "primary":
        return P.only_task_line_differs(None, t, fewshot)
    from wf.research.x34 import babyai as B
    from wf.research.x34 import tau_items as T

    neutral = {"babyai": B.NEUTRAL_LINE, "tau": T.NEUTRAL_LINE}[t["env"]]
    lines = {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "absent": neutral}
    for yn in ("", "yn_"):
        ms = {a: render(name, None, t, yn + a, fewshot) for a in lines}
        ref = ms["aligned"]
        for a, m in ms.items():
            if len(m) != len(ref) or any(x != y for x, y in zip(m[:-1], ref[:-1])):
                return False
            if m[-1]["content"].count(lines[a]) != 1 or \
                    m[-1]["content"].replace(lines[a], "\0") != ref[-1]["content"].replace(lines["aligned"], "\0"):
                return False
    return True


# ---------------- the pre-specified robustness subset ----------------

ROBUSTNESS_PAIRS = 500
CORE_U = 600


def robustness_subset(records: list[dict], n_pairs: int = ROBUSTNESS_PAIRS, core_u: int = CORE_U) -> list[dict]:
    """The matched U items among the first `core_u` U items in world-seed order (the both-readouts core), at most
    `n_pairs` of them, in world-seed order, each followed by one N0 item (`items.n0_for`: its paired partner in a
    paired build, otherwise the first unused N0 item in world-seed order with the same match key). Chosen from builder
    fields only (world seed, `n0_matched`, partner id, match key), before any score."""
    from wf.research.x34v2.items import n0_for

    first = sorted((r for r in records if r["item_set"] == "u"), key=lambda r: r["world_seed"])[:core_u]
    u = [r for r in first if r.get("n0_matched")][:n_pairs]
    return [x for pair in zip(u, n0_for(u, records)) for x in pair]
