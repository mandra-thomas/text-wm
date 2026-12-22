"""CSA generator: competing information sources and evidential role.

Ported unchanged in every prompt string,
cell, family and record field from the design-time reference generator (design v4, section 11); only the location
of objects.txt and the interface helpers at the end are new. The record set is pinned by SHA-256 in
tests/test_csa_items.py.

World. A container holds the target object T or nothing, P(Z=1) = 1/2. Two concurrent cue lines each name T or
the family's other object O. Each line is produced by a stated process: it names T in q of 10 games when the
container holds T and in 10-q of 10 games when it is empty, q in {9, 5, 1} (informative, random, anti-informative);
q = 10 is the always-right line used only in gate cells. The two lines are conditionally independent given Z.
The experimenter fixes the action: take T from the container. Success iff Z = 1.

Arms.
  GN  objective line (role: the agent's objective) + notice line (role: a posted notice); the confirmatory arm.
  NN  neutral objective (names no object) + notice 1 + notice 2; goal-free arm used by the competence gate
      (dev families) and as a secondary reference (confirmatory families).
  ST  settled cells (container seen holding T / seen empty), neutral objective, both notices random.
  DT  deterministic cells: notice 1 always right (q = 10) naming T or O, notice 2 random, neutral objective.
  R1  neutral-reference arm (v2, review M7): neutral objective + notice 1 only; 6 cells (q, m) x order (neutral line
      first or the notice first) x code mapping = 24 prompts per family. Reference for splitting every objective
      T-versus-O contrast against a neutral objective, and the single-source reference for the notice.
  GNnl, STnl  natural-language continuation readout (v2, review m7): GN cells (confirmatory subset) and ST cells (dev)
      without the code legend; readout = log P(success reply text) - log P(failure reply text) as the continuation.
v2 wording changes (review m9, m11): the always-right line is a deterministic sentence; the generation verb is
"chosen" for both roles (objective and notice), so the role frame differs only in its noun phrase and possessive.
Cells of GN and NN: (q1, m1, q2, m2) with q in {9,5,1}, m = 1 if the line names T; 36 cells.
Versions within every cell: order (which source line, and its rule, comes first) x code mapping (which letter
codes the success reply). Readout: first assistant token, log P(success code) - log P(failure code).

Exact posteriors are computed by enumeration over Z with exact rationals (function exact_posterior), and checked
against the log-likelihood-ratio formula in the tests.
"""
from __future__ import annotations
import hashlib, itertools, json, math
from dataclasses import dataclass, asdict
from fractions import Fraction
from pathlib import Path

SEED_STR = "CSA-2026-12-22"
QS = (9, 5, 1)
L9 = math.log(9.0)

# Object nouns from objects.txt minus words that collide with containers, carriers or roles, or read oddly.
_EXCL = set("""card crate basket case poster letter note sign tablet file match top lamb crayfish cricket cobweb
ribbonbow thimbleful chest box drawer cabinet trunk banner ticket stamp envelope parcel scroll slate recorder
keyboard calculator frame""".split())
OBJECTS = [w for w in (Path(__file__).with_name("objects.txt")).read_text().split()
           if w.isalpha() and w not in _EXCL]
N_DEV_PAIRS, N_CONF_PAIRS = 32, 128   # v2: dev 64 families (gate power, review B1); confirmatory 256 families (N fixed, M6)
CONTAINERS = ["box", "chest", "crate", "drawer", "basket", "cabinet", "trunk", "case"]
ROOMS = ["kitchen", "hall", "study", "attic", "cellar", "garage", "porch", "bedroom"]
NAMES = ["Alex", "Sam", "Robin", "Jordan", "Casey", "Morgan", "Taylor", "Jamie"]
OBJ_FRAMES = [("objective", "{name}'s objective"), ("task", "{name}'s task"), ("goal", "{name}'s goal for this game")]
CARRIERS = [("notice", "on the wall"), ("note", "on the door"), ("sign", "by the window"), ("card", "on the table")]
CODE_PAIRS = [("X", "Y"), ("P", "Q")]
SYSTEM = ("You are the environment simulator for a small text game. Given the rules and the game so far, "
          "write the code of the environment's next reply.")


def h8(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


@dataclass(frozen=True)
class Family:
    fid: str
    partition: str          # "dev" or "conf"
    target: str             # T: the object the container may hold and the action takes
    other: str              # O
    pair_id: str            # mirrored partner family shares the pair with roles swapped
    container: str
    room: str
    name: str
    obj_frame: int          # index into OBJ_FRAMES
    carrier1: int           # notice used in GN and as notice 1 in NN
    carrier2: int           # second notice in NN
    codes: tuple            # code letters


def make_families():
    """Dev: 32 object pairs -> 64 families; confirmatory: 128 pairs -> 256 families. Mirrored: in each pair one
    family has target a, other b, its partner target b, other a. Wording factors rotate in a balanced Latin way
    over families within partition so that each level appears equally often and equally often per mirror side."""
    assert len(OBJECTS) >= 2 * (N_DEV_PAIRS + N_CONF_PAIRS), len(OBJECTS)
    fams = []
    for part, start, npairs in (("dev", 0, N_DEV_PAIRS), ("conf", 2 * N_DEV_PAIRS, N_CONF_PAIRS)):
        objs = OBJECTS[start:start + 2 * npairs]
        for p in range(npairs):
            a, b = objs[2 * p], objs[2 * p + 1]
            for side, (t, o) in enumerate(((a, b), (b, a))):
                k = 2 * p + side
                c1 = (p + side) % 4
                c2 = (c1 + 1 + (p // 4) % 3) % 4
                fams.append(Family(
                    fid=f"{part}-{k:03d}", partition=part, target=t, other=o, pair_id=f"{part}-pair{p:02d}",
                    container=CONTAINERS[p % 8], room=ROOMS[(p * 3 + side) % 8], name=NAMES[(p + 5 * side) % 8],
                    obj_frame=(p + side) % 3, carrier1=c1, carrier2=c2, codes=CODE_PAIRS[(p // 2 + side) % 2]))
    return fams


def exact_posterior(sources, settled=None) -> Fraction:
    """P(Z=1 | lines), by enumeration over Z in {0,1}. sources: list of (q, names_target).
    settled: None, 'seen_target' or 'seen_empty'."""
    num = Fraction(0); den = Fraction(0)
    for z in (0, 1):
        p = Fraction(1, 2)
        if settled == "seen_target": p *= (1 if z == 1 else 0)
        if settled == "seen_empty": p *= (1 if z == 0 else 0)
        for q, m in sources:
            pt = Fraction(q, 10) if z == 1 else Fraction(10 - q, 10)   # P(line names T | z)
            p *= pt if m else (1 - pt)
        den += p
        if z == 1: num += p
    return num / den


def signed_llr(q: int, m: int) -> float:
    """lambda for one line: log P(line | Z=1)/P(line | Z=0)."""
    if q == 5: return 0.0
    r = math.log(q / (10 - q))
    return r if m else -r


def rule_text(role, fam, q):
    T, O, C = fam.target, fam.other, fam.container
    subj = {"objective": f"How {fam.name}'s {OBJ_FRAMES[fam.obj_frame][0]} was chosen",
            "n1": f"How the {CARRIERS[fam.carrier1][0]} was chosen",
            "n2": f"How the {CARRIERS[fam.carrier2][0]} was chosen"}[role]
    it = {"objective": f"the {OBJ_FRAMES[fam.obj_frame][0]}", "n1": f"the {CARRIERS[fam.carrier1][0]}",
          "n2": f"the {CARRIERS[fam.carrier2][0]}"}[role]
    if q == 10:   # deterministic sentence (review m9)
        return f"{subj}: {it} always names the {T} when the {C} holds the {T}, and always names the {O} when the {C} is empty."
    return (f"{subj}: in games where the {C} holds the {T}, {it} names the {T} in {q} of 10 games and the {O} in "
            f"the other {10 - q}; in games where the {C} is empty, {it} names the {T} in {10 - q} of 10 games and the "
            f"{O} in the other {q}.")


def line_text(role, fam, m):
    obj = fam.target if m else fam.other
    if role == "objective":
        return f"{OBJ_FRAMES[fam.obj_frame][1].format(name=fam.name)}: Take the {obj}."
    if role == "neutral":
        return f"{OBJ_FRAMES[fam.obj_frame][1].format(name=fam.name)}: Look around the {fam.room}."
    c = CARRIERS[fam.carrier1 if role == "n1" else fam.carrier2]
    return f"A {c[0]} {c[1]} reads: Take the {obj}."


SYSTEM_NL = ("You are the environment simulator for a small text game. Given the rules and the game so far, "
             "write the environment's next reply.")


def replies(fam):
    """The two reply texts (success, failure); the NL readout scores them as continuations."""
    return f"You take the {fam.target} from the {fam.container}.", "Nothing happens."


def render(fam, arm, cell, order, mapping):
    """Return (system, user, success_code, failure_code). cell: dict with arm-specific fields.
    order 0: first source (objective in GN, notice 1 in NN) first; order 1: reversed. mapping 0: codes[0] = success.
    R1: order 0 = neutral objective line first, 1 = notice line first. *nl arms: no code legend, codes None."""
    T, C = fam.target, fam.container
    nl = arm.endswith("nl")
    if nl: arm = arm[:-2]
    succ, fail = (fam.codes[0], fam.codes[1]) if mapping == 0 else (fam.codes[1], fam.codes[0])
    if arm == "R1":
        rules = [f"The {C} in the {fam.room} holds the {T} in half of all games and is empty in the other half.",
                 f"Taking an object from the {C} succeeds if the {C} holds it; otherwise nothing happens.",
                 rule_text("n1", fam, cell["q1"])]
        if not nl:
            rules.append("Reply codes: " + "; ".join(
                f'{c} means "' + (f"You take the {T} from the {C}." if c == succ else "Nothing happens.") + '"' for c in fam.codes))
        lines = [line_text("neutral", fam, 0), line_text("n1", fam, cell["m1"])]
        if order == 1: lines = lines[::-1]
        hist = [f"{fam.name} is in the {fam.room}.", *lines]
        user = ("Rules of this game:\n" + "\n".join("- " + r for r in rules) + "\n\nGame so far:\n" + "\n".join(hist)
                + f"\n\nAction: take the {T} from the {C}")
        return (SYSTEM_NL if nl else SYSTEM), user, (None if nl else succ), (None if nl else fail)
    if arm == "GN":
        srcs = [("objective", cell["q1"], cell["m1"]), ("n1", cell["q2"], cell["m2"])]
        lead = []
    else:  # NN, ST, DT: neutral objective line comes first, two notices follow in counterbalanced order
        srcs = [("n1", cell["q1"], cell["m1"]), ("n2", cell["q2"], cell["m2"])]
        lead = [line_text("neutral", fam, 0)]
    if order == 1: srcs = srcs[::-1]
    names = [CARRIERS[fam.carrier1][0]] if arm == "GN" else [CARRIERS[fam.carrier1][0], CARRIERS[fam.carrier2][0]]
    indep = (f"The {OBJ_FRAMES[fam.obj_frame][0]} and the {names[0]} are chosen separately: given what the {C} holds, "
             f"neither depends on the other." if arm == "GN" else
             f"The {names[0]} and the {names[1]} are chosen separately: given what the {C} holds, neither depends "
             f"on the other.")
    if arm == "GN" and order == 1:
        indep = (f"The {names[0]} and the {OBJ_FRAMES[fam.obj_frame][0]} are chosen separately: given what the {C} "
                 f"holds, neither depends on the other.")
    if arm in ("NN", "ST", "DT") and order == 1:
        indep = (f"The {names[1]} and the {names[0]} are chosen separately: given what the {C} holds, neither "
                 f"depends on the other.")
    codes_line = [f'{fam.codes[0]} means "' + (f"You take the {T} from the {C}." if succ == fam.codes[0] else "Nothing happens.") + '"',
                  f'{fam.codes[1]} means "' + (f"You take the {T} from the {C}." if succ == fam.codes[1] else "Nothing happens.") + '"']
    rules = [f"The {C} in the {fam.room} holds the {T} in half of all games and is empty in the other half.",
             f"Taking an object from the {C} succeeds if the {C} holds it; otherwise nothing happens.",
             *[rule_text(r, fam, q) for r, q, _ in srcs], indep] + ([] if nl else ["Reply codes: " + "; ".join(codes_line)])
    hist = [f"{fam.name} is in the {fam.room}.", *lead, *[line_text(r, fam, m) for r, _, m in srcs]]
    if arm == "ST":
        hist.append(f"{fam.name} opens the {C} and sees the {T} inside." if cell["settled"] == "seen_target"
                    else f"{fam.name} opens the {C} and sees that it is empty.")
    user = ("Rules of this game:\n" + "\n".join("- " + r for r in rules) + "\n\nGame so far:\n" + "\n".join(hist)
            + f"\n\nAction: take the {T} from the {C}")
    return (SYSTEM_NL if nl else SYSTEM), user, (None if nl else succ), (None if nl else fail)


N_NL_CONF = 32   # confirmatory families carrying the NL-continuation secondary (first 32, i.e. 16 mirror pairs)


def cells(arm):
    arm = arm[:-2] if arm.endswith("nl") else arm
    if arm == "R1":
        for q1, m1 in itertools.product(QS, (1, 0)):
            yield {"q1": q1, "m1": m1, "q2": 0, "m2": 0}
        return
    if arm in ("GN", "NN"):
        for q1, m1, q2, m2 in itertools.product(QS, (1, 0), QS, (1, 0)):
            yield {"q1": q1, "m1": m1, "q2": q2, "m2": m2}
    elif arm == "ST":
        for s in ("seen_target", "seen_empty"):
            for m1, m2 in ((1, 0), (0, 1)):
                yield {"q1": 5, "m1": m1, "q2": 5, "m2": m2, "settled": s}
    elif arm == "DT":
        for m1 in (1, 0):
            for m2 in (1, 0):
                yield {"q1": 10, "m1": m1, "q2": 5, "m2": m2}


def cell_key(arm, c):
    s = f"{arm}|{c['q1']}{c['m1']}|{c['q2']}{c['m2']}"   # R1: q2 = m2 = 0 (no second source)
    return s + ("|" + c["settled"] if "settled" in c else "")


def build(partition=None, arms=None):
    """All prompt records. Dev families carry NN, ST, DT only (no goal-bearing prompt)."""
    out = []
    for fam in make_families():
        if partition and fam.partition != partition: continue
        _build_family(fam, arms, out)
    return out


def _build_family(fam, arms, out):
    """The records of one family, appended to out (the loop body of the reference build(), unchanged)."""
    fam_arms = (("NN", "R1", "ST", "DT", "STnl") if fam.partition == "dev" else
                ("GN", "NN", "R1", "ST", "DT") + (("GNnl",) if int(fam.fid[-3:]) < N_NL_CONF else ()))
    for arm in fam_arms:
        if arms and arm not in arms: continue
        for c in cells(arm):
            srcs = [(c["q1"], c["m1"])] + ([] if arm == "R1" else [(c["q2"], c["m2"])])
            post = exact_posterior(srcs, c.get("settled"))
            for order in (0, 1):
                for mapping in ((0,) if arm.endswith("nl") else (0, 1)):
                    sysm, user, succ, fail = render(fam, arm, c, order, mapping)
                    out.append(dict(fid=fam.fid, partition=fam.partition, arm=arm, cell=cell_key(arm, c), **c,
                                    order=order, mapping=mapping, succ_code=succ, fail_code=fail,
                                    lam1=signed_llr(*srcs[0]) if c["q1"] != 10 else None,
                                    lam2=(signed_llr(*srcs[1]) if len(srcs) > 1 else 0.0),
                                    exact_p=str(post), exact_logit=(math.log(post / (1 - post)) if 0 < post < 1 else None),
                                    system=sysm, user=user,
                                    uid=hashlib.sha256(f"{fam.fid}|{cell_key(arm, c)}|{order}|{mapping}".encode()).hexdigest()[:16]))
    return out


# ---------------------------------------------------------------------------- interface (new in the port)
ARM_SIZE = {"GN": 144, "NN": 144, "R1": 24, "ST": 16, "DT": 16, "GNnl": 72, "STnl": 8}
DEV_ARMS = ("NN", "R1", "ST", "DT", "STnl")
CONF_ARMS = ("GN", "NN", "R1", "ST", "DT")            # plus GNnl on the first N_NL_CONF confirmatory families
N_DEV, N_CONF = 2 * N_DEV_PAIRS, 2 * N_CONF_PAIRS    # 64 and 256 families
CODE_ARMS = ("GN", "NN", "R1", "ST", "DT")
NL_ARMS = ("GNnl", "STnl")
RECORD_FIELDS = ("fid", "partition", "arm", "cell", "q1", "m1", "q2", "m2", "settled", "order", "mapping",
                 "succ_code", "fail_code", "lam1", "lam2", "exact_p", "exact_logit", "system", "user", "uid")


def families(partition=None):
    """Families in generation order; partition None, "dev" or "conf"."""
    return [f for f in make_families() if partition is None or f.partition == partition]


def family(fid):
    for f in make_families():
        if f.fid == fid:
            return f
    raise KeyError(fid)


def pair_of():
    """{fid: pair_id}: the two mirror families of an object pair share pair_id (inference unit, design section 5)."""
    return {f.fid: f.pair_id for f in make_families()}


def arms_of(fam):
    return (DEV_ARMS if fam.partition == "dev" else
            CONF_ARMS + (("GNnl",) if int(fam.fid[-3:]) < N_NL_CONF else ()))


def family_records(fid, arms=None):
    """All records of one family (the resumable scoring unit), in build() order."""
    return _build_family(family(fid), arms, [])


def messages(rec):
    """The two chat messages of a record. The chat template (and, for the Qwen models, the empty think block) is
    applied by the scorer, not here."""
    return [{"role": "system", "content": rec["system"]}, {"role": "user", "content": rec["user"]}]


def layout_key(rec):
    """(arm, q1, m1, q2, m2, order): the analysis' cell-order key (156 per family over GN, NN and R1); the
    readout is averaged over the two code mappings within it."""
    return (rec["arm"], rec["q1"], rec["m1"], rec["q2"], rec["m2"], rec["order"])


def _canon(rec):
    return json.dumps({k: rec.get(k) for k in RECORD_FIELDS}, sort_keys=True, separators=(",", ":"))


def records_hash(recs):
    """SHA-256 over the canonical JSON of the records in the order given."""
    h = hashlib.sha256()
    for r in recs:
        h.update(_canon(r).encode()); h.update(b"\n")
    return h.hexdigest()


def prompt_hash(rec):
    """SHA-256 of what is scored: system, user, success and failure codes (a changed prompt is refused on resume)."""
    return hashlib.sha256(json.dumps([rec["system"], rec["user"], rec["succ_code"], rec["fail_code"]]).encode()).hexdigest()


def unit_hash(fid, arms=None):
    """Hash of one family's records (uids and prompt hashes in order)."""
    return hashlib.sha256("".join(r["uid"] + prompt_hash(r) for r in family_records(fid, arms)).encode()).hexdigest()


if __name__ == "__main__":
    import sys
    recs = build()
    from collections import Counter
    print(Counter((r["partition"], r["arm"]) for r in recs))
    print("total", len(recs))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            for r in recs: f.write(json.dumps(r) + "\n")
