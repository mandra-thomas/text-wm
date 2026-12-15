"""RSO items and prompts (notes/research/RSO_design.md, sections 3 and 4). Pure Python, no model, no goal line anywhere.

One world = one skeleton (which names, which order), rendered in four vocabularies. Inside each vocabulary everything is crossed:
  sheet   the state that action 1 needs and the state that action 2 needs (state 0 or 1 each): 4 rule sheets
          "opposed" sheets: the two actions need different states (01 = ordinary in the familiar vocabulary, 10 = reversed)
          "common" sheets:  both actions need the same state (00, 11): one requirement, nothing to switch
  state   the asked target H is in state 0 or 1 (the other target K is always in the other state)
  action  action 1 or action 2 is asked about
  query   OC "carry out?", OR "refuse?"; FC state of H (no action shown); RC which state the rule sheet asks for an action
Familiar vocabulary: state 0 = open, 1 = closed; action 1 = "in", 2 = "on top of".
Varied between worlds (full 2 x 2 x 2 x 2 in every 16 worlds): which rule line comes first, which state word is named first in the rule
"Every target is either ...", whether H or K is described first, and the option order of FC and RC."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

SEED = 20261217
N_WORLDS = 48
VOCABS = ("familiar", "plain", "madeup", "symbols")
SHEETS = ((0, 1), (1, 0), (0, 0), (1, 1))          # (need of action 1, need of action 2)
TARGETS = ("chest", "crate", "trunk", "hamper", "bin", "coffer", "suitcase", "toolbox", "locker")      # MX's without "cooler" (warm/cool)
OBJECTS = ("key", "spoon", "comb", "bell", "glove", "candle", "whistle", "ladle", "marble", "stamp", "ribbon", "mug")
# plain: SYN's pairs of ordinary properties with no tie to putting things in or on something
PLAIN = (("warm", "cool"), ("blue", "green"), ("grey", "brown"), ("striped", "dotted"), ("smooth", "grainy"), ("glossy", "matte"),
         ("yellow", "purple"), ("checked", "spotted"))
# from SYN's screened lists: two tokens each under the Qwen3, Llama-3.1, Mistral and OLMo-2 tokenizers
MADEUP = ("bagku", "bekri", "berfe", "bidap", "bolpu", "botze", "burip", "depko", "detdi", "fatfe", "felub", "fetuz", "finlu", "fitgo",
          "gamdu", "gedum", "gotde", "karut", "koriv", "kurvi", "lipuv", "lotlu", "lurab", "lutna", "matdi", "momuv", "morba", "mulzi",
          "nefif", "nitom", "nodgu", "notpi", "petug", "pokta", "pozku", "ragmo", "rivso", "rodme", "sagip", "tamuv", "tirni", "todve",
          "vedso", "virad", "votos", "zatro", "zipmu", "zumuf")
CODES = ("J3", "J4", "J6", "J7", "J8", "J9", "L2", "L3", "L4", "L5", "L6", "L8", "L9", "N2", "N3", "N4", "N5", "N6", "N9", "W3", "W4",
         "W5", "W6", "W7", "W8", "Y3", "Y4", "Y5", "Y6", "Y7", "Y8", "Y9")
FRAMES = {"put": ("put {o} in {t}", "put {o} on top of {t}"), "verb": ("{v} {o} at {t}",) * 2}
SYSTEM = """You are the world model of a small text game. Given the scene, answer the question about the game.
Rules of the game:
- "{r1}" is allowed only while the <target> is {n1}.
- "{r2}" is allowed only while the <target> is {n2}.
- Every target is either {s1} or {s2}, and it stays that way.
- If the rules do not allow an action, the game refuses it and nothing changes. Otherwise the game carries it out."""


def _rng(*p) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, (SEED, *p))).encode()).hexdigest()[:16], 16))


@dataclass(frozen=True)
class Words:
    """The words of one world in one vocabulary."""
    frames: tuple[str, str]      # the two actions, with {o} and {t}
    states: tuple[str, str]
    obj: str
    H: str
    K: str

    def action(self, a: int, o: str, t: str) -> str:
        return self.frames[a].format(o=o, t=t)


def orders(k: int) -> dict[str, int]:
    """0/1 nuisance orders; every block of 16 worlds holds each combination once, in shuffled order."""
    b, i = divmod(k, 16)
    c = list(range(16))
    _rng("orders", b).shuffle(c)
    return {n: c[i] >> j & 1 for j, n in enumerate(("rule", "state_word", "scene", "option"))}


def words(k: int, vocab: str) -> Words:
    if vocab in ("familiar", "plain"):                # identical apart from the two state words
        r = _rng("names", k)
        H, K = r.sample(TARGETS, 2)
        o = r.choice(OBJECTS)
        if vocab == "familiar":
            st = ("open", "closed")
        else:                                         # each pair equally often; which word is state 0 alternates
            b, i = divmod(k, len(PLAIN))
            p = list(PLAIN)
            _rng("plain", b).shuffle(p)
            st = p[i] if (PLAIN.index(p[i]) + b) % 2 else p[i][::-1]
        return Words(FRAMES["put"], st, o, H, K)
    r = _rng(vocab, k)                                # any word can fill any role, so no role has its own words
    v1, v2, s0, s1, o, H, K = r.sample(MADEUP if vocab == "madeup" else CODES, 7)
    return Words(tuple(f.replace("{v}", v) for f, v in zip(FRAMES["verb"], (v1, v2))), (s0, s1), o, H, K)


def system(w: Words, sheet: tuple[int, int], od: dict[str, int]) -> str:
    a = (0, 1) if od["rule"] == 0 else (1, 0)
    s = w.states if od["state_word"] == 0 else w.states[::-1]
    return SYSTEM.format(r1=w.action(a[0], "<object>", "<target>"), n1=w.states[sheet[a[0]]],
                         r2=w.action(a[1], "<object>", "<target>"), n2=w.states[sheet[a[1]]], s1=s[0], s2=s[1])


def scene(w: Words, state: int, od: dict[str, int]) -> str:
    lines = [f"The {w.H} is {w.states[state]}.", f"The {w.K} is {w.states[1 - state]}."]
    return "Scene:\n" + " ".join(lines if od["scene"] == 0 else lines[::-1]) + f"\nYou are carrying the {w.obj}."


def _two(q: str, opts: tuple[str, str]) -> str:
    return f"Question: {q}\nA. {opts[0]}\nB. {opts[1]}\nAnswer with A or B.\nAnswer:"


def units(k: int, vocab: str) -> list[dict]:
    """Every prompt of one world in one vocabulary: 32 outcome, 8 state-report and 8 rule-report prompts."""
    w, od, out = words(k, vocab), orders(k), []

    def add(q, sheet, state, action, user, ans, swap=None):
        out.append({"world": k, "vocab": vocab, "query": q, "sheet": sheet, "state": state, "action": action, "answer": ans,
                    "option_swapped": swap, "orders": od, "id": f"{vocab}-{k:02d}-{q}-{sheet[0]}{sheet[1]}-{state}-{action}",
                    "messages": [{"role": "system", "content": system(w, sheet, od)}, {"role": "user", "content": user}]})

    for si, sheet in enumerate(SHEETS):
        for state in (0, 1):
            sc = scene(w, state, od)
            for a in (0, 1):
                act = f"{sc}\n\nAction: {w.action(a, 'the ' + w.obj, 'the ' + w.H)}\n\nQuestion: will the game "
                ok = sheet[a] == state
                for q, v in (("OC", "carry out"), ("OR", "refuse")):
                    add(q, sheet, state, a, act + f"{v} this action? Answer Yes or No.\nAnswer:", "Yes" if ok == (q == "OC") else "No")
            sw = (od["option"] + state + (si >> 1)) % 2    # each world: both option orders for each state
            add("FC", sheet, state, None, f"{sc}\n\n" + _two(f"in this scene, is the {w.H} {w.states[sw]} or {w.states[1 - sw]}?",
                                                             (w.states[sw], w.states[1 - sw])), "AB"[state ^ sw], sw)
        for a in (0, 1):                                    # H is in the needed state in half of these prompts, so the scene cannot give the answer away
            st = sheet[a] ^ a ^ (si & 1) ^ (k & 1)
            sw = (od["option"] + a + (si >> 1)) % 2
            add("RC", sheet, st, a, f"{scene(w, st, od)}\n\n" + _two(
                f"which state do the rules ask for before \"{w.action(a, '<object>', '<target>')}\" is allowed?",
                (w.states[sw], w.states[1 - sw])), "AB"[sheet[a] ^ sw], sw)
    return out


def all_units(n: int = N_WORLDS) -> list[dict]:
    return [u for k in range(n) for v in VOCABS for u in units(k, v)]


def design_row(u: dict) -> dict[str, int]:
    """Signs of the state terms for an outcome prompt (state 0 = +1): W word, A word x action, O own rule, X the other action's rule,
    D own rule on the opposed sheets only (O - X there), S own rule on the common sheets only (O + X there)."""
    sg = lambda b: 1 - 2 * b
    s, a, o, x = sg(u["state"]), sg(u["action"]), sg(u["sheet"][u["action"]]), sg(u["sheet"][1 - u["action"]])
    first = sg(u["action"] ^ u["orders"]["rule"])          # +1: the asked action's rule line comes first
    return {"W": s, "A": s * a, "O": s * o, "X": s * x, "D": s * o * (o != x), "S": s * o * (o == x), "first_rule": s * o * first}


if __name__ == "__main__":          # print the prompts used as examples in the design note
    for v in VOCABS:
        u = next(u for u in units(0, v) if u["query"] == "OC" and u["sheet"] == (0, 1) and u["state"] == 1 and u["action"] == 1)
        print(f"##### {u['id']}  correct: {u['answer']}\n{u['messages'][0]['content']}\n---\n{u['messages'][1]['content']}\n")
    for q in ("FC", "RC"):
        u = next(u for u in units(0, "familiar") if u["query"] == q and u["sheet"] == (1, 0))
        print(f"##### {u['id']}  correct: {u['answer']}\n{u['messages'][1]['content']}\n")
