"""Frozen parser (byte-identical copy in recon_v2_frozen.py) plus strata and family-M facts defined outside it."""
import hashlib
from collections import defaultdict
from pathlib import Path
from . import params as P
from .recon_v2_frozen import reconstruct, CASES, run_cases, RE_TR, RE_PICK, RE_PUT, RE_ON, RE_OFF, RE_INST  # noqa: F401

FROZEN_SHA = "6b82c85f6adfae2d8d7cd99885d993867e3b2e48315ca1813793096479691129"
FROZEN_PATH = Path(__file__).with_name("recon_v2_frozen.py")


def frozen_sha() -> str:
    return hashlib.sha256(FROZEN_PATH.read_bytes()).hexdigest()


def is_loop(steps) -> bool:
    run = best = 0
    prev = object()
    for a, _ in steps:
        run = run + 1 if a == prev else 1
        prev = a
        best = max(best, run)
    return best >= P.LOOP_RUN


def criterion_vs_env(steps, g) -> bool:
    """R4 stratum (v3_cpu_checks.undone): a goal-type instance received the required transformation and lost it."""
    if g["kind"] not in ("heat", "cool", "clean"):
        return False
    flags, ever = defaultdict(set), defaultdict(set)
    for _, o in steps:
        m = RE_TR.search((o or "").lower())
        if m and m.group(2) == g["obj"]:
            f = flags[m.group(3)]
            f.add(m.group(1)); ever[m.group(3)].add(m.group(1))
            if m.group(1) == "heat": f.discard("cool")
            if m.group(1) == "cool": f.discard("heat")
    return any(g["kind"] in ever[i] and g["kind"] not in flags[i] for i in ever)


def strata(steps, g) -> dict:
    r = reconstruct(steps, g)
    return dict(refusal=bool(r["refusal"]), goal_engaged=bool(r["ever_held"] or r["refusal"]),
                near_miss=bool(r["ever_put_goal"]), never_held=not r["ever_held"],
                two_diff_instances=bool(r["two_diff_instances"]), lamp=g["kind"] == "light", loop=is_loop(steps),
                criterion_vs_env=criterion_vs_env(steps, g), len_le8=len(steps) <= 8)


def fz_truth(steps, g) -> dict:
    """Ground truth for G-FACT, read from observation lines with the frozen parser's regexes and rules (location of each
    goal-type instance seen picked or put, its clean/hot/cold flags with R4, and the lamp flag of R2). Returns
    {"objects": {"<obj> <n>": {"location": "<rec> <n>"|"held", "clean": bool, "hot": bool, "cold": bool}},
     "lamp_on_where_held": bool or None (non-lamp tasks)}."""
    loc, flags, held = {}, defaultdict(set), set()
    lamps_on, here_seen, lit = set(), set(), False
    for act, obs in steps:
        a, o = (act or "").lower().strip(), (obs or "").lower()
        nothing = o.strip().startswith("nothing happens")
        if a.startswith("go to ") and o.startswith("you arrive"):
            here_seen = set(RE_INST.findall(o))
        elif a.startswith(("examine", "look")) and not nothing:
            here_seen |= set(RE_INST.findall(o))
        for m in RE_PICK.finditer(o):
            inst = (m.group(1), m.group(2)); held.add(inst); loc.pop(inst, None)
        for m in RE_PUT.finditer(o):
            inst = (m.group(1), m.group(2)); held.discard(inst); loc[inst] = (m.group(3), m.group(4))
        for m in RE_TR.finditer(o):
            f = flags[(m.group(2), m.group(3))]
            if m.group(1) == "heat": f.discard("cool")
            if m.group(1) == "cool": f.discard("heat")
            f.add(m.group(1))
        for m in RE_ON.finditer(o): lamps_on.add((m.group(1), m.group(2))); here_seen.add((m.group(1), m.group(2)))
        for m in RE_OFF.finditer(o): lamps_on.discard((m.group(1), m.group(2)))
        if g["kind"] == "light" and (lamps_on & here_seen) and any(i[0] == g["obj"] for i in held): lit = True
    objs = {}
    for inst in sorted(set(loc) | held | set(flags), key=lambda i: (i[0], int(i[1]))):
        if inst[0] != g["obj"]:
            continue
        objs[f"{inst[0]} {inst[1]}"] = dict(location="held" if inst in held else
                                            (f"{loc[inst][0]} {loc[inst][1]}" if inst in loc else "unknown"),
                                            clean="clean" in flags[inst], hot="heat" in flags[inst], cold="cool" in flags[inst])
    return dict(objects=objs, lamp_on_where_held=lit if g["kind"] == "light" else None)


def fz_field_accuracy(parsed: dict, truth: dict) -> tuple[int, int]:
    """(correct, total) fields. Every truth instance has 4 fields (location, clean, hot, cold); an instance missing from
    the statement counts all 4 wrong; extra instances are ignored; lamp tasks add one field. Unparsed statement: parsed=None."""
    tot = cor = 0
    objs = (parsed or {}).get("objects", {})
    for k, t in truth["objects"].items():
        p = objs.get(k)
        for f in ("location", "clean", "hot", "cold"):
            tot += 1
            cor += int(p is not None and p.get(f) == t[f])
    if truth["lamp_on_where_held"] is not None:
        tot += 1
        cor += int((parsed or {}).get("lamp_on_where_held") == truth["lamp_on_where_held"])
    return cor, tot
