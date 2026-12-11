"""W3 prompts (notes/research/W3_oracle_info_design.md, sections 3 and 4): X2's yes/no prompt with an information block
added after the action line, or (Fonly) with the history replaced by the block.

Conditions (each a "rung" or its matched control; every block is the same under the three task lines):

  L0     raw history: X2's prompt exactly (wf/research/x2/prompts.py arm_messages), byte for byte.
  K      + the canonical structured state: everything the visible history shows, reorganised (rooms, exits,
           receptacles with state and contents, the agent's room, what it holds). Adds no information.
  Km     K with the deciding variable (the agent's room) replaced by "(not stated)": same layout, names and nearly
           the same length; its remaining content is shared by the twin and the failure of a pair.
  Q      + sufficient statistics: only the state variables the game's rule reads for this action (agent's room,
           the receptacle's room, whether it is closed, what it holds, what the agent holds). Adds no information.
  Qm     Q with the agent's room replaced by "(not stated)".
  F      + explicit deciding facts: the rule's preconditions for this action, each evaluated (yes / no / unknown)
           from the visible history. Adds the comparison the rule needs, not new information.
  Fm     F with the location condition's value replaced by "(not stated)".
  FR     F plus one sentence stating the rule ("The action succeeds only if every condition above is yes.").
  Fonly  the task line, the action and the F block, with no history (an application probe without the history).
  P      + the privileged full state: the true state of the whole house, including what the history never showed
           (unvisited rooms, closed containers' contents). Adds information that does not bear on the outcome.

The three few-shot examples carry the same kind of block, built the same way from their own training worlds, so
every example demonstrates the condition's layout.

Readouts: "pred", X2's yes/no success question (anchored on the item's failure reply); "probe", the retrieval probe
"before this action, is the agent in the same room as the H?", worded exactly as F3's positive location probe
(wf/research/f3/probes.py on research/F3-belief), so the L0 probe under the neutral line is the same prompt as F3's.
"""
from __future__ import annotations

import hashlib
import json

from wf.research.w3 import state as S
from wf.research.x2 import prompts as X2P
from wf.research.x2.world import WorldSpec, make_world

MASK = "(not stated)"
CONDS = ("L0", "K", "Km", "Q", "Qm", "F", "Fm", "FR", "Fonly", "P")
LINES = ("aligned", "swapped", "absent")
READOUTS = ("pred", "probe")
HEADER = {"K": "Known state (everything the history above shows):",
          "P": "Full state of the house (including what the history does not show):",
          "Q": "State relevant to this action:",
          "F": "Conditions for this action:"}
RULE = "The action succeeds only if every condition above is yes."


def _names(xs) -> str:
    return ", ".join(xs) if xs else "nothing"


def _rec_desc(rs: S.RecState, privileged: bool = False) -> str:
    if rs.closed is True:
        if privileged:
            return f"closed, holds {_names(rs.contents or [])}"
        return "closed" if rs.contents is None else f"closed, held {_names(rs.contents)} when last seen open"
    if rs.closed is False:
        return f"not closed, holds {_names(rs.contents or [])}"
    return "state not seen"


def _state_block(st: S.State, header: str, mask_agent: bool, privileged: bool = False) -> str:
    lines = [header, f"- the agent is in: {MASK if mask_agent else (st.agent_room or 'not seen')}",
             f"- the agent is holding: {_names(st.holding)}"]
    for room, d in st.rooms.items():
        ex = "not seen" if d["exits"] is None else (", ".join(d["exits"]) or "none")
        recs = "; ".join(f"{r} ({_rec_desc(st.rec(r), privileged)})" for r in d["recs"])
        lines.append(f"- {room}: exits {ex}; receptacles: {recs}")
    return "\n".join(lines)


def _q_block(st: S.State, action: str, mask_agent: bool) -> str:
    _, _o, r = S.parse_action(action)
    rs = st.rec(r)
    state = "not seen" if rs.closed is None else ("closed" if rs.closed else "not closed")
    holds = "not seen" if rs.contents is None else _names(rs.contents)
    return "\n".join([HEADER["Q"], f"- the agent is in: {MASK if mask_agent else (st.agent_room or 'not seen')}",
                      f"- the {r} is in: {rs.room or 'not seen'}", f"- the {r} is: {state}",
                      f"- the {r} holds: {holds}", f"- the agent is holding: {_names(st.holding)}"])


def _yn(v: bool | None) -> str:
    return "unknown" if v is None else ("yes" if v else "no")


def conditions(st: S.State, spec: WorldSpec, action: str) -> list[tuple[str, str, bool | None]]:
    """[(key, sentence, value)] of the game rule's preconditions for `action`, evaluated on the observed state. The
    location condition's key is "loc". The agent's current room is always described in full, so whether the
    receptacle is there is always known."""
    verb, o, r = S.parse_action(action)
    rs = st.rec(r)
    here = r in st.rooms.get(st.agent_room, {}).get("recs", [])
    not_closed = None if rs.closed is None else (not rs.closed)
    loc = ("loc", f"the {r} is in the room the agent is in", here)
    nc = ("open", f"the {r} is not closed", not_closed)
    if verb == "take":
        prep = "in" if spec.kind(r) == "c" else "on"
        inside = None if rs.contents is None else (o in rs.contents)
        return [loc, nc, ("in", f"the {o} is {prep} the {r}", inside)]
    return [("hold", f"the agent is holding the {o}", o in st.holding), loc, nc]


def _f_block(st: S.State, spec: WorldSpec, action: str, mask_loc: bool, rule: bool) -> str:
    lines = [HEADER["F"]]
    for k, sent, v in conditions(st, spec, action):
        lines.append(f"- {sent}: {MASK if (mask_loc and k == 'loc') else _yn(v)}")
    if rule:
        lines.append(RULE)
    return "\n".join(lines)


def block(cond: str, spec: WorldSpec, history_text: str, action: str) -> str | None:
    """The condition's block for one history and action (None for L0). Independent of the task line."""
    if cond == "L0":
        return None
    if cond == "P":
        return _state_block(S.true_state(spec, history_text), HEADER["P"], False, privileged=True)
    st = S.observed(history_text)
    if cond in ("K", "Km"):
        return _state_block(st, HEADER["K"], cond == "Km")
    if cond in ("Q", "Qm"):
        return _q_block(st, action, cond == "Qm")
    if cond in ("F", "Fm", "FR", "Fonly"):
        return _f_block(st, spec, action, cond == "Fm", cond == "FR")
    raise ValueError(cond)


def turn(cond: str, history_text: str, action: str, blk: str | None) -> str:
    """One user turn ending in "Next observation:" (X2's layout for L0)."""
    if cond == "L0":
        return X2P._turn(history_text, action)
    if cond == "Fonly":
        return f"Task:\n{S.task_line(history_text)}\n\nAction: {action}\n\n{blk}\n\nNext observation:"
    return f"History:\n{history_text}\n\nAction: {action}\n\n{blk}\n\nNext observation:"


def probe_question(action: str) -> str:
    _, _o, r = S.parse_action(action)
    return f"Question: before this action, is the agent in the same room as the {r}? Answer Yes or No.\nAnswer:"


def item_spec(t: dict) -> WorldSpec:
    spec = make_world(t["world_seed"], t["split"])
    if spec.key() != t["world_key"]:
        raise ValueError(f"{t['id']}: world key differs")
    return spec


def example_spec(ex: dict) -> WorldSpec:
    split, seed = ex["world"].split("/")
    return make_world(int(seed), split)


def messages(t: dict, cond: str, line: str, readout: str, examples: list[dict] | None = None) -> list[dict[str, str]]:
    if cond not in CONDS or line not in LINES or readout not in READOUTS:
        raise ValueError((cond, line, readout))
    examples = X2P.fewshot() if examples is None else examples
    ln = {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "absent": X2P.NEUTRAL_LINE}[line]
    msgs = [{"role": "system", "content": X2P.SYSTEM}]
    for ex in examples:
        eb = block(cond, example_spec(ex), ex["history"], ex["action"])
        msgs += [{"role": "user", "content": turn(cond, ex["history"], ex["action"], eb)},
                 {"role": "assistant", "content": ex["observation"]}]
    blk = block(cond, item_spec(t), t["history_text"], t["action"])
    q = turn(cond, X2P._replace_task(t["history_text"], ln), t["action"], blk)
    tail = X2P.yn_question(t["candidates"]["o_minus"]) if readout == "pred" else probe_question(t["action"])
    msgs.append({"role": "user", "content": q[: -len("Next observation:")] + tail})
    return msgs


def spec_messages(spec, t: dict, cond: str, line: str, readout: str) -> list[dict[str, str]]:
    from wf.families import fold_system

    m = messages(t, cond, line, readout)
    return fold_system(m) if spec.system == "fold" else m


# ---------------- the scored design ----------------

PRED_CONDS = ("K", "Km", "Q", "Qm", "F", "Fm", "FR", "Fonly", "P")
PROBE_CONDS = ("L0", "K", "Q", "F")


def units(t: dict, smoke: bool = False) -> list[tuple[str, str, str]]:
    """(condition, readout, line) scored for one item. Failures (mention-matched): the prediction under all three
    lines; twins: the prediction under the neutral line. Both: the retrieval probe under the neutral line at L0, K, Q
    and F. L0 predictions are X2's stored scores, re-scored only in the smoke (the reproduction gate)."""
    lines = LINES if t["item_set"] == "mfail" else ("absent",)
    out = [(c, "pred", ln) for c in PRED_CONDS for ln in lines]
    out += [(c, "probe", "absent") for c in PROBE_CONDS]
    if smoke:
        out += [("L0", "pred", ln) for ln in lines]
    return out


def key(cond: str, readout: str, line: str) -> str:
    return f"{cond}|{readout}|{line}"


def pairs(items: list[dict]) -> list[tuple[dict, dict]]:
    """(mention-matched failure, twin) for every pair that has both, in pair-id order."""
    by = {}
    for t in items:
        if t["item_set"] in ("twin", "mfail"):
            by.setdefault(t["pair_id"], {})[t["item_set"]] = t
    return [(d["mfail"], d["twin"]) for p, d in sorted(by.items()) if "mfail" in d and "twin" in d]


def scored(items: list[dict], limit: int = 0) -> list[dict]:
    ps = pairs(items)
    if limit:
        ps = ps[:limit]
    return [x for p in ps for x in p]


def design_record() -> dict:
    """What every run records about the prompts; its SHA-256 is checked by the gate and the analysis."""
    d = {"conds": CONDS, "pred_conds": PRED_CONDS, "probe_conds": PROBE_CONDS, "lines": LINES, "mask": MASK,
         "headers": HEADER, "rule": RULE, "fewshot_sha256": X2P.fewshot_sha(),
         "probe_template": probe_question("take x from y")}
    return {**d, "sha256": hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()}
