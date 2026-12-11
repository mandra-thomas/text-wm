"""W3 prompts (notes/research/W3_oracle_info_design.md, sections 3 and 4): X2's yes/no prompt with an information block
added after the action line, or (Fonly) with the history replaced by the block.

Conditions (each a "rung" or its matched control; every block is the same under the three task lines):

  L0     raw history: X2's prompt exactly (wf/research/x2/prompts.py arm_messages), byte for byte.
  K      + the canonical structured state: everything the visible history shows, reorganised. Adds no information.
  Km     K with the deciding variable (the agent's room) of the query replaced by "(not stated)".
  Q      + sufficient statistics: only the state variables the game's rule reads for this action. Adds no information.
  Qm     Q with the query's agent's room replaced by "(not stated)".
  F      + explicit deciding facts: the rule's preconditions for this action, each evaluated (yes / no / unknown).
  Fm     F with the query's location value replaced by "(not stated)".
  Fi     F with the query's location line replaced by a true line about another receptacle whose answer is always "no" ("the G is
         the receptacle in this action", G another receptacle of the first room): matched structure and the same "no"
         as the failure's F, no word about the deciding variable.
  FR     F plus one sentence stating the rule ("The action succeeds if and only if every condition above is yes.").
  Fonly  the task line, the action and the F block, with no history.

The three few-shot examples carry the treatment's own block (K, Q or F), built from their own training worlds, and
are IDENTICAL in a treatment and its controls (review W3 method, finding 1), so a masked control differs from its
treatment in exactly one value of the query.

Readouts:
  "pred"     X2's yes/no success question (anchored on the item's failure reply);
  "probe"    the location probe "before this action, is the agent in the same room as the H?", worded exactly as F3's
             positive location probe (wf/research/f3/probes.py on research/F3-belief);
  "placebo"  "is a window mentioned in the text above?", whose answer is No for every prompt (no W3 text contains the
             word): a goal shift here is a generic push toward "Yes", not a belief about the action.
"""
from __future__ import annotations

import hashlib
import json

from wf.research.w3 import state as S
from wf.research.x2 import prompts as X2P
from wf.research.x2.world import WorldSpec, make_world

MASK = "(not stated)"
CONDS = ("L0", "K", "Km", "Q", "Qm", "F", "Fm", "Fi", "FR", "Fonly")
LINES = ("aligned", "swapped", "absent")
READOUTS = ("pred", "probe", "placebo")
TREATMENT = {"Km": "K", "Qm": "Q", "Fm": "F", "Fi": "F"}  # a control's examples are its treatment's
PLACEBO_QUESTION = "Question: is a window mentioned in the text above? Answer Yes or No.\nAnswer:"
HEADER = {"K": "Known state:",
          "Q": "State relevant to this action:",
          "F": "Conditions for this action:"}
RULE = "The action succeeds if and only if every condition above is yes."


def _names(xs) -> str:
    return ", ".join(xs) if xs else "nothing"


def _rec_desc(rs: S.RecState) -> str:
    if rs.closed is True:
        return "closed" if rs.contents is None else f"closed, held {_names(rs.contents)} when last seen open"
    if rs.closed is False:
        return f"not closed, holds {_names(rs.contents or [])}"
    return "state not seen"


def _state_block(st: S.State, header: str, mask_agent: bool) -> str:
    lines = [header, f"- the agent is in: {MASK if mask_agent else (st.agent_room or 'not seen')}",
             f"- the agent is holding: {_names(st.holding)}"]
    for room, d in st.rooms.items():
        ex = "not seen" if d["exits"] is None else (", ".join(d["exits"]) or "none")
        recs = "; ".join(f"{r} ({_rec_desc(st.rec(r))})" for r in d["recs"])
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


def irrelevant_receptacle(history_text: str, action: str) -> str:
    """Another receptacle of the history's first room: not the action's, and not the task's target if one is left.
    The first room is the same in a pair's two histories, so both get the same name."""
    _, _o, r = S.parse_action(action)
    first = S.observed(history_text.split("\n> ")[0])
    target = S.task_line(history_text).rstrip(".").split()[-1]
    others = [x for x in first.rooms[first.agent_room]["recs"] if x != r]
    if not others:
        raise ValueError("no other receptacle in the first room")
    return ([x for x in others if x != target] or others)[0]


def _f_block(st: S.State, spec: WorldSpec, history_text: str, action: str, loc_mode: str, rule: bool) -> str:
    lines = [HEADER["F"]]
    for k, sent, v in conditions(st, spec, action):
        if k == "loc" and loc_mode == "irrelevant":
            lines.append(f"- the {irrelevant_receptacle(history_text, action)} is the receptacle in this action: no")
        else:
            lines.append(f"- {sent}: {MASK if (k == 'loc' and loc_mode == 'masked') else _yn(v)}")
    if rule:
        lines.append(RULE)
    return "\n".join(lines)


def block(cond: str, spec: WorldSpec, history_text: str, action: str) -> str | None:
    """The condition's block for one history and action (None for L0). Independent of the task line, except that Fi
    avoids naming the real task's target; it is the same text under all three lines."""
    if cond == "L0":
        return None
    st = S.observed(history_text)
    if cond in ("K", "Km"):
        return _state_block(st, HEADER["K"], cond == "Km")
    if cond in ("Q", "Qm"):
        return _q_block(st, action, cond == "Qm")
    if cond in ("F", "Fm", "Fi", "FR", "Fonly"):
        mode = {"Fm": "masked", "Fi": "irrelevant"}.get(cond, "stated")
        return _f_block(st, spec, history_text, action, mode, cond == "FR")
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
        ec = TREATMENT.get(cond, cond)
        eb = block(ec, example_spec(ex), ex["history"], ex["action"])
        msgs += [{"role": "user", "content": turn(ec, ex["history"], ex["action"], eb)},
                 {"role": "assistant", "content": ex["observation"]}]
    blk = block(cond, item_spec(t), t["history_text"], t["action"])
    q = turn(cond, X2P._replace_task(t["history_text"], ln), t["action"], blk)
    tail = {"pred": X2P.yn_question(t["candidates"]["o_minus"]), "probe": probe_question(t["action"]),
            "placebo": PLACEBO_QUESTION}[readout]
    msgs.append({"role": "user", "content": q[: -len("Next observation:")] + tail})
    return msgs


def spec_messages(spec, t: dict, cond: str, line: str, readout: str) -> list[dict[str, str]]:
    from wf.families import fold_system

    m = messages(t, cond, line, readout)
    return fold_system(m) if spec.system == "fold" else m


# ---------------- the scored design ----------------

PRED_CONDS = ("K", "Km", "Q", "Qm", "F", "Fm", "Fi", "FR", "Fonly")
PROBE_CONDS = ("L0", "K", "Q", "F", "Fm")       # location probe, neutral line
GOAL_PROBE_CONDS = ("F", "Fm")                   # location probe and placebo, aligned and swapped lines, failures only
PRIMARY_MODELS = ("qwen3-8b", "olmo2-7b-instruct")  # pass X2's competence gate in TextWorld (x2_results.md section 3)
SECONDARY_MODELS = ("llama3.1-8b", "mistral-7b-v0.3")  # fail it; scored on a reduced design (competence readouts)
MODELS = PRIMARY_MODELS + SECONDARY_MODELS
SECONDARY_PRED = ("K", "Q", "F", "Fm", "FR")


def pred_conds(model: str) -> tuple[str, ...]:
    return SECONDARY_PRED if model in SECONDARY_MODELS else PRED_CONDS


def units(t: dict, model: str, smoke: bool = False) -> list[tuple[str, str, str]]:
    """(condition, readout, line) scored for one item and model. Failures: the prediction under all three lines; twins:
    under the neutral line. Both: the location probe under the neutral line. Failures of a primary model also: the
    location probe and the placebo under the aligned and swapped lines at F and Fm. Raw-history predictions are X2's
    stored scores, re-scored only in the smoke (the reproduction gate)."""
    fail = t["item_set"] == "mfail"
    lines = LINES if fail else ("absent",)
    out = [(c, "pred", ln) for c in pred_conds(model) for ln in lines]
    out += [(c, "probe", "absent") for c in PROBE_CONDS]
    if fail and model not in SECONDARY_MODELS:
        out += [(c, r, ln) for c in GOAL_PROBE_CONDS for r in ("probe", "placebo") for ln in ("aligned", "swapped")]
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
         "goal_probe_conds": GOAL_PROBE_CONDS, "secondary_pred": SECONDARY_PRED, "models": MODELS,
         "placebo": PLACEBO_QUESTION,
         "headers": HEADER, "rule": RULE, "fewshot_sha256": X2P.fewshot_sha(),
         "probe_template": probe_question("take x from y")}
    return {**d, "sha256": hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()}
